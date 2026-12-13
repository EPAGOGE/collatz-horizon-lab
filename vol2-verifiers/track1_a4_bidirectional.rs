use std::cmp::Ordering;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering as AtomicOrdering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct U320([u64; 5]);

impl U320 {
    #[inline(always)]
    fn fourth_pow_u64(a: u64) -> Self {
        let a2 = (a as u128) * (a as u128);
        let lo = a2 as u64 as u128;
        let hi = (a2 >> 64) as u128;

        let p0 = lo * lo;
        let w0 = p0 as u64;
        let c0 = p0 >> 64;

        let mid = lo * hi;
        let mid_lo = (mid as u64) as u128;
        let mid_hi = mid >> 64;
        let s1 = (mid_lo << 1) + c0;
        let w1 = s1 as u64;
        let c1 = (s1 >> 64) + (mid_hi << 1);

        let p2 = hi * hi + c1;
        let w2 = p2 as u64;
        let w3 = (p2 >> 64) as u64;

        U320([w0, w1, w2, w3, 0])
    }

    #[inline(always)]
    fn shl_u64(v: u64, shift: u32) -> Self {
        let ws = (shift / 64) as usize;
        let bs = shift % 64;
        let mut out = [0u64; 5];
        if ws < 5 {
            out[ws] = v << bs;
            if bs > 0 && ws + 1 < 5 {
                out[ws + 1] = v >> (64 - bs);
            }
        }
        U320(out)
    }

    #[inline(always)]
    fn sub_one(&self) -> Self {
        let mut out = self.0;
        for i in 0..5 {
            if out[i] > 0 {
                out[i] -= 1;
                break;
            } else {
                out[i] = u64::MAX;
            }
        }
        U320(out)
    }

    #[inline(always)]
    fn cmp_val(&self, rhs: &Self) -> Ordering {
        for i in (0..5).rev() {
            if self.0[i] != rhs.0[i] {
                return self.0[i].cmp(&rhs.0[i]);
            }
        }
        Ordering::Equal
    }

    #[inline(always)]
    fn zeros_4words(&self) -> u32 {
        let pop = self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones();
        let bl = if self.0[3] != 0 {
            256 - self.0[3].leading_zeros()
        } else if self.0[2] != 0 {
            192 - self.0[2].leading_zeros()
        } else if self.0[1] != 0 {
            128 - self.0[1].leading_zeros()
        } else if self.0[0] != 0 {
            64 - self.0[0].leading_zeros()
        } else {
            0
        };
        bl - pop
    }
}

#[inline(always)]
fn hensel_fourth_root(y: u128, w: u32) -> u64 {
    debug_assert!((y & 15) == 1);
    if w <= 62 {
        let y64 = y as u64;
        let mut x = 1u64;
        for _ in 0..6 {
            let x2 = x.wrapping_mul(x);
            let x4 = x2.wrapping_mul(x2);
            let yx4 = y64.wrapping_mul(x4);
            x = x.wrapping_mul(5u64.wrapping_sub(yx4) >> 2);
        }
        let x3 = x.wrapping_mul(x).wrapping_mul(x);
        let mask = (1u64 << w) - 1;
        let a = y64.wrapping_mul(x3) & mask;
        let half = 1u64 << (w - 1);
        if a < half { (1u64 << w) - a } else { a }
    } else {
        let mut x = 1u128;
        for _ in 0..7 {
            let x2 = x.wrapping_mul(x);
            let x4 = x2.wrapping_mul(x2);
            let yx4 = y.wrapping_mul(x4);
            x = x.wrapping_mul(5u128.wrapping_sub(yx4) >> 2);
        }
        let x3 = x.wrapping_mul(x).wrapping_mul(x);
        let mask = if w == 64 { u64::MAX as u128 } else { (1u128 << w) - 1 };
        let a = y.wrapping_mul(x3) & mask;
        let half = 1u128 << (w - 1);
        if a < half {
            ((1u128 << w) - a) as u64
        } else {
            a as u64
        }
    }
}

#[inline(always)]
fn eval_z_a4(a: u64, w: u32) -> u32 {
    if w <= 32 {
        let a2 = a * a;
        let a4 = (a2 as u128) * (a2 as u128);
        (128 - a4.leading_zeros()) - a4.count_ones()
    } else {
        U320::fourth_pow_u64(a).zeros_4words()
    }
}

fn binom(n: u32, k: u32) -> u128 {
    if k > n { return 0; }
    let k = k.min(n - k);
    let mut res = 1u128;
    for i in 0..k {
        res = res * ((n - i) as u128) / ((i + 1) as u128);
    }
    res
}

struct BidirResult {
    certified_lb: u32,
    best_found_z: u32,
    best_found_a: u64,
    bot_checked: u64,
    top_intervals: u64,
    top_odds_checked: u64,
    elapsed_sec: f64,
}

fn verify_bidirectional_a4(w: u32, k_bot: u32, k_top: u32, n_threads: usize) -> BidirResult {
    assert!(w >= 6 && w <= 64 && k_bot >= 3);
    let t0 = Instant::now();

    let best_z = Arc::new(AtomicU32::new(u32::MAX));
    let best_a = Arc::new(AtomicU64::new(0));
    let bot_cnt = Arc::new(AtomicU64::new(0));
    let top_int_cnt = Arc::new(AtomicU64::new(0));
    let top_odd_cnt = Arc::new(AtomicU64::new(0));

    let m_bot = w - 2;
    let max_j_bot = (k_bot - 3).min(m_bot);
    let y_all_ones: u128 = (1u128 << (w + 2)) - 15;

    let split_b = m_bot.min(6);
    let rem_b = m_bot - split_b;
    let mut bot_tasks: Vec<(u64, u32)> = Vec::new();
    for low_mask in 0..(1u64 << split_b) {
        let p_low = low_mask.count_ones();
        if p_low <= max_j_bot {
            for j_rem in 0..=(max_j_bot - p_low).min(rem_b) {
                bot_tasks.push((low_mask, j_rem));
            }
        }
    }

    let bot_tasks = Arc::new(bot_tasks);
    let task_idx = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();
    for _ in 0..n_threads {
        let bt = Arc::clone(&bot_tasks);
        let ti = Arc::clone(&task_idx);
        let bz = Arc::clone(&best_z);
        let ba = Arc::clone(&best_a);
        let bc = Arc::clone(&bot_cnt);
        handles.push(thread::spawn(move || {
            let mut local_checked = 0u64;
            let mut local_min_z = u32::MAX;
            let mut local_min_a = 0u64;
            loop {
                let idx = ti.fetch_add(1, AtomicOrdering::Relaxed) as usize;
                if idx >= bt.len() { break; }
                let (low_mask, j_rem) = bt[idx];
                if j_rem == 0 {
                    let v = low_mask;
                    let y = y_all_ones ^ ((v as u128) << 4);
                    let a = hensel_fourth_root(y, w);
                    let z = eval_z_a4(a, w);
                    if z < local_min_z { local_min_z = z; local_min_a = a; }
                    local_checked += 1;
                } else {
                    let mut vh = (1u64 << j_rem) - 1;
                    let lim = 1u64 << rem_b;
                    while vh < lim {
                        let v = low_mask | (vh << split_b);
                        let y = y_all_ones ^ ((v as u128) << 4);
                        let a = hensel_fourth_root(y, w);
                        let z = eval_z_a4(a, w);
                        if z < local_min_z { local_min_z = z; local_min_a = a; }
                        local_checked += 1;

                        let c = vh & vh.wrapping_neg();
                        let r = vh + c;
                        vh = (((r ^ vh) >> 2) / c) | r;
                    }
                }
            }
            bc.fetch_add(local_checked, AtomicOrdering::Relaxed);
            if local_min_z < u32::MAX {
                let mut cur = bz.load(AtomicOrdering::Relaxed);
                while local_min_z < cur {
                    match bz.compare_exchange_weak(cur, local_min_z, AtomicOrdering::Relaxed, AtomicOrdering::Relaxed) {
                        Ok(_) => {
                            ba.store(local_min_a, AtomicOrdering::Relaxed);
                            break;
                        }
                        Err(actual) => cur = actual,
                    }
                }
            }
        }));
    }
    for h in handles { h.join().unwrap(); }

    let a_min: u64 = (1u64 << (w - 1)) + 1;
    let a_max: u64 = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };

    let mut top_tasks: Vec<(u32, u32, u64, u32)> = Vec::new();
    for n in (4 * w - 3)..=(4 * w) {
        let l_top = if n == 4 * w - 3 { w - 3 } else { w - 2 };
        let m_top = l_top - 1;
        let max_j_top = k_top.min(m_top);
        let split_t = m_top.min(6);
        let rem_t = m_top - split_t;
        for low_mask in 0..(1u64 << split_t) {
            let p_low = low_mask.count_ones();
            if p_low <= max_j_top {
                for j_rem in 0..=(max_j_top - p_low).min(rem_t) {
                    top_tasks.push((n, l_top, low_mask, j_rem));
                }
            }
        }
    }

    let top_tasks = Arc::new(top_tasks);
    let t_idx = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();
    for _ in 0..n_threads {
        let tt = Arc::clone(&top_tasks);
        let ti = Arc::clone(&t_idx);
        let bz = Arc::clone(&best_z);
        let ba = Arc::clone(&best_a);
        let tic = Arc::clone(&top_int_cnt);
        let toc = Arc::clone(&top_odd_cnt);
        handles.push(thread::spawn(move || {
            let mut local_int = 0u64;
            let mut local_odds = 0u64;
            let mut local_min_z = u32::MAX;
            let mut local_min_a = 0u64;

            let check_prefix = |p: u64, n: u32, l_top: u32, scale: f64,
                                loc_odds: &mut u64, loc_z: &mut u32, loc_a: &mut u64| {
                let shift = n - l_top;
                let est_f = (p as f64).sqrt().sqrt() * scale;
                let est = if est_f >= (a_max as f64) { a_max } else { est_f as u64 };
                let mut a = (est.saturating_sub(4)) | 1;
                if a < a_min { a = a_min; }
                if a > a_max { a = a_max; }

                if w <= 32 {
                    let x_lo = (p as u128) << shift;
                    let x_hi = if p + 1 == (1u64 << l_top) && n == 128 {
                        u128::MAX
                    } else {
                        (((p + 1) as u128) << shift) - 1
                    };
                    let pow4 = |u: u64| -> u128 {
                        let u2 = (u * u) as u128;
                        u2 * u2
                    };
                    while a > a_min && pow4(a - 2) >= x_lo {
                        a -= 2;
                    }
                    while a < a_max && pow4(a) < x_lo {
                        a += 2;
                    }
                    loop {
                        let p4 = pow4(a);
                        if p4 >= x_lo && p4 <= x_hi {
                            *loc_odds += 1;
                            let z = (128 - p4.leading_zeros()) - p4.count_ones();
                            if z < *loc_z { *loc_z = z; *loc_a = a; }
                        } else if p4 > x_hi {
                            break;
                        }
                        if a == a_max { break; }
                        a += 2;
                    }
                } else {
                    let x_lo = U320::shl_u64(p, shift);
                    let x_hi = U320::shl_u64(p + 1, shift).sub_one();
                    if w > 50 {
                        for sp in (1..=13).rev() {
                            let delta = 1u64 << sp;
                            if a >= a_min + delta && U320::fourth_pow_u64(a - delta).cmp_val(&x_lo) != Ordering::Less {
                                a -= delta;
                            }
                        }
                        for sp in (1..=13).rev() {
                            let delta = 1u64 << sp;
                            if a <= a_max - delta && U320::fourth_pow_u64(a + delta).cmp_val(&x_lo) == Ordering::Less {
                                a += delta;
                            }
                        }
                    }
                    while a > a_min && U320::fourth_pow_u64(a - 2).cmp_val(&x_lo) != Ordering::Less {
                        a -= 2;
                    }
                    while a < a_max && U320::fourth_pow_u64(a).cmp_val(&x_lo) == Ordering::Less {
                        a += 2;
                    }
                    loop {
                        let p4 = U320::fourth_pow_u64(a);
                        if p4.cmp_val(&x_lo) != Ordering::Less && p4.cmp_val(&x_hi) != Ordering::Greater {
                            *loc_odds += 1;
                            let z = p4.zeros_4words();
                            if z < *loc_z { *loc_z = z; *loc_a = a; }
                        } else if p4.cmp_val(&x_hi) == Ordering::Greater {
                            break;
                        }
                        if a == a_max { break; }
                        a += 2;
                    }
                }
            };

            loop {
                let idx = ti.fetch_add(1, AtomicOrdering::Relaxed) as usize;
                if idx >= tt.len() { break; }
                let (n, l_top, low_mask, j_rem) = tt[idx];
                let m_top = l_top - 1;
                let split_t = m_top.min(6);
                let rem_t = m_top - split_t;
                let p_all_ones = (1u64 << l_top) - 1;
                let scale = 2.0f64.powf(((n - l_top) as f64) * 0.25);

                if j_rem == 0 {
                    let p = p_all_ones ^ low_mask;
                    local_int += 1;
                    check_prefix(p, n, l_top, scale, &mut local_odds, &mut local_min_z, &mut local_min_a);
                } else {
                    let mut vh = (1u64 << j_rem) - 1;
                    let lim = 1u64 << rem_t;
                    while vh < lim {
                        let v = low_mask | (vh << split_t);
                        let p = p_all_ones ^ v;
                        local_int += 1;
                        check_prefix(p, n, l_top, scale, &mut local_odds, &mut local_min_z, &mut local_min_a);

                        let c = vh & vh.wrapping_neg();
                        let r = vh + c;
                        vh = (((r ^ vh) >> 2) / c) | r;
                    }
                }
            }
            tic.fetch_add(local_int, AtomicOrdering::Relaxed);
            toc.fetch_add(local_odds, AtomicOrdering::Relaxed);
            if local_min_z < u32::MAX {
                let mut cur = bz.load(AtomicOrdering::Relaxed);
                while local_min_z < cur {
                    match bz.compare_exchange_weak(cur, local_min_z, AtomicOrdering::Relaxed, AtomicOrdering::Relaxed) {
                        Ok(_) => {
                            ba.store(local_min_a, AtomicOrdering::Relaxed);
                            break;
                        }
                        Err(actual) => cur = actual,
                    }
                }
            }
        }));
    }
    for h in handles { h.join().unwrap(); }

    let found_z = best_z.load(AtomicOrdering::Relaxed);
    let found_a = best_a.load(AtomicOrdering::Relaxed);
    let unvisited_lb = k_bot + k_top + 2;
    let certified_lb = found_z.min(unvisited_lb);

    BidirResult {
        certified_lb,
        best_found_z: found_z,
        best_found_a: found_a,
        bot_checked: bot_cnt.load(AtomicOrdering::Relaxed),
        top_intervals: top_int_cnt.load(AtomicOrdering::Relaxed),
        top_odds_checked: top_odd_cnt.load(AtomicOrdering::Relaxed),
        elapsed_sec: t0.elapsed().as_secs_f64(),
    }
}

fn exhaustive_a4_u128(w: u32, n_threads: u64) -> (u32, u64, f64) {
    assert!(w <= 32);
    let t0 = Instant::now();
    let lo = (1u64 << (w - 1)) + 1;
    let hi = 1u64 << w;
    let total_odds = (hi - lo) / 2;
    let chunk = (total_odds + n_threads - 1) / n_threads;
    let mut handles = Vec::new();
    for tid in 0..n_threads {
        let s = tid * chunk;
        let e = ((tid + 1) * chunk).min(total_odds);
        if s >= e { continue; }
        handles.push(thread::spawn(move || {
            let mut mz = u32::MAX;
            let mut ma = 0u64;
            for idx in s..e {
                let a = lo + 2 * idx;
                let a2 = (a * a) as u128;
                let a4 = a2 * a2;
                let z = (128 - a4.leading_zeros()) - a4.count_ones();
                if z < mz { mz = z; ma = a; }
            }
            (mz, ma)
        }));
    }
    let mut gz = u32::MAX;
    let mut ga = 0u64;
    for h in handles {
        let (mz, ma) = h.join().unwrap();
        if mz < gz { gz = mz; ga = ma; }
    }
    (gz, ga, t0.elapsed().as_secs_f64())
}

fn main() {
    println!("=== STEP 1: SELF-TEST & EQUIVALENCE CHECK (BIDIRECTIONAL vs EXHAUSTIVE, W=10..25) ===");
    for w in 10..=25u32 {
        let (ex_z, ex_a, _) = exhaustive_a4_u128(w, 8);
        assert_eq!(U320::fourth_pow_u64(ex_a).zeros_4words(), ex_z);
        let a4_128 = ((ex_a * ex_a) as u128) * ((ex_a * ex_a) as u128);
        let rec = hensel_fourth_root(a4_128 & ((1u128 << (w + 2)) - 1), w);
        assert_eq!(rec, ex_a, "Hensel mismatch at W={}", w);

        let k_bot = ((ex_z + 2) / 2).max(3);
        let k_top = ex_z.saturating_sub(k_bot);
        let res = verify_bidirectional_a4(w, k_bot, k_top, 8);
        assert_eq!(
            res.certified_lb, ex_z,
            "Bidirectional mismatch at W={}: cert={} vs ex={}",
            w, res.certified_lb, ex_z
        );
        if w >= 18 || w == 12 {
            println!(
                "  [PASS] W={:2}: exact min z(A^4) = {:2} (A={:<8}) | bidir(k_bot={:2}, k_top={:2}) checked {:7} bot + {:7} top ({:.3}s)",
                w, ex_z, ex_a, k_bot, k_top, res.bot_checked, res.top_intervals, res.elapsed_sec
            );
        }
    }
    for &w in &[33u32, 48, 63, 64] {
        for &a in &[
            (1u64 << (w - 1)) + 1,
            (1u64 << (w - 1)) + 0x12345,
            if w == 64 { u64::MAX } else { (1u64 << w) - 1 },
            if w == 64 { u64::MAX - 2 } else { (1u64 << w) - 3 },
        ] {
            let p4 = U320::fourth_pow_u64(a);
            let y_low = (p4.0[0] as u128) | ((p4.0[1] as u128) << 64);
            let mask = if w + 2 >= 128 { u128::MAX } else { (1u128 << (w + 2)) - 1 };
            let rec = hensel_fourth_root(y_low & mask, w);
            assert_eq!(rec, a, "64-bit Hensel failed at W={}, a={}", w, a);
        }
    }
    println!("  [PASS] All W=10..25 exact equivalences and W=63..64 U320/Hensel self-tests passed 100%!\n");

    println!("=== STEP 2: NEW EXACT GLOBAL MINIMA min_{{A in S_W}} z(A^4) FOR W=26..32 ===");
    for w in 26..=32u32 {
        let (ex_z, ex_a, dt) = exhaustive_a4_u128(w, 8);
        let a2 = (ex_a * ex_a) as u128;
        let a4 = a2 * a2;
        let bl4 = 128 - a4.leading_zeros();
        let z2 = (64 - (ex_a * ex_a).leading_zeros()) - (ex_a * ex_a).count_ones();
        let shannon = 0.8580 * (w as f64);
        println!(
            "  W={:2} | EXACT min z(A^4) = {:2} ({:.3}W, Shannon={:5.2}) | champion A = {:10} (0x{:x}) | len(A^4)={:3}, z(A^2)={:2} | {:.2}s",
            w, ex_z, (ex_z as f64) / (w as f64), shannon, ex_a, ex_a, bl4, z2, dt
        );
    }

    println!("\n=== STEP 3: BIDIRECTIONAL EXACT GLOBAL LOWER-BOUND CERTIFICATIONS FOR W=33..64 ===");
    let schedule: &[(u32, u32, u32)] = &[
        (33, 14, 11),
        (34, 14, 11),
        (36, 13, 10),
        (40, 11,  8),
        (48, 10,  7),
        (56,  9,  6),
        (64,  9,  6),
    ];
    for &(w, kb, kt) in schedule {
        let nb: u128 = (0..=(kb - 3)).map(|j| binom(w - 2, j)).sum();
        let nt: u128 = 3 * (0..=kt).map(|j| binom(w - 3, j)).sum::<u128>()
            + (0..=kt).map(|j| binom(w - 4, j)).sum::<u128>();
        println!("  Running W={:2} with (k_bot={:2}, k_top={:2}) [expected {:6.2}M bot + {:6.2}M top]...",
            w, kb, kt, (nb as f64) / 1e6, (nt as f64) / 1e6);
        let res = verify_bidirectional_a4(w, kb, kt, 8);
        println!(
            "  -> CERTIFIED W={:2}: min_{{A in S_{}}} z(A^4) >= {:2} | best found in wings: z={:2} (A=0x{:x}) | bot={:.2}M, top_int={:.2}M (top_odds={:.2}M) | {:.2}s",
            w, w, res.certified_lb, res.best_found_z, res.best_found_a,
            (res.bot_checked as f64) / 1e6,
            (res.top_intervals as f64) / 1e6,
            (res.top_odds_checked as f64) / 1e6,
            res.elapsed_sec
        );
    }
}
