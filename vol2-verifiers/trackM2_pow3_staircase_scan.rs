//! Track M2: Exhaustive Full-Precision Scan of 3^M (M = 1..50,000) &
//! Exact 128-Bit 2-Adic Tail Certificate up to M = 100,000,000 (W ~ 1.585e8).
//!
//! Measures for every M = 1..50,000:
//!   1. Zero density z(3^M) / W_M
//!   2. Minimal signed-digit (NAF) weight density w_pm(3^M) / W_M via exact XOR identity popcount(3^M ^ 3^(M+1))
//!   3. Max contiguous 0-run g_0(3^M), 1-run g_1(3^M), and g_max(3^M) / log_2(W_M)
//!   4. Leading top 1-run g_top1(3^M) and second-bit 0-run g_top0(3^M) (convergents of log_2 3)
//!   5. Direct test against ANY periodic negative-borrow staircase 2^W - sum_{j=1}^{k-1} 2^(jm) + C
//! And certifies for M = 1..100,000,000 via exact u128 arithmetic mod 2^128 that 3^M never has
//! a low-weight staircase tail |3^M mod 2^128| <= 2^80 (ruling out all T5 staircases up to W > 1.58e8).

use std::time::Instant;

fn bit_len_limbs(limbs: &[u64]) -> usize {
    if let Some(&top) = limbs.last() {
        (limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize)
    } else {
        0
    }
}

fn popcount_limbs(limbs: &[u64]) -> usize {
    limbs.iter().map(|w| w.count_ones() as usize).sum()
}

fn mul3_limbs(limbs: &[u64], out: &mut Vec<u64>) {
    out.clear();
    out.reserve(limbs.len() + 1);
    let mut carry: u128 = 0;
    for &w in limbs {
        let prod = (w as u128) * 3 + carry;
        out.push(prod as u64);
        carry = prod >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
}

fn xor_popcount_limbs(a: &[u64], b: &[u64]) -> usize {
    let n = a.len().min(b.len());
    let mut cnt = 0usize;
    for i in 0..n {
        cnt += (a[i] ^ b[i]).count_ones() as usize;
    }
    for &w in &a[n..] {
        cnt += w.count_ones() as usize;
    }
    for &w in &b[n..] {
        cnt += w.count_ones() as usize;
    }
    cnt
}

/// Returns (g0_max, g1_max, g_top1, g_top0, g_bot0) across exact W_M bits of `limbs`.
fn run_stats_limbs(limbs: &[u64], w_m: usize) -> (usize, usize, usize, usize, usize) {
    let mut g0_max = 0usize;
    let mut g1_max = 0usize;
    let mut cur_bit = 1u64; // limbs[0] is odd
    let mut cur_len = 0usize;

    let full_words = w_m / 64;
    let rem_bits = w_m % 64;

    for &word in &limbs[..full_words] {
        if word == 0 && cur_bit == 0 {
            cur_len += 64;
            continue;
        }
        if word == u64::MAX && cur_bit == 1 {
            cur_len += 64;
            continue;
        }
        let mut rem = 64usize;
        let mut v = word;
        while rem > 0 {
            let chunk = if cur_bit == 0 {
                v.trailing_zeros() as usize
            } else {
                v.trailing_ones() as usize
            };
            let take = chunk.min(rem);
            if take > 0 {
                cur_len += take;
                rem -= take;
                if take < 64 {
                    v >>= take;
                } else {
                    v = 0;
                }
            }
            if rem > 0 {
                if cur_bit == 0 {
                    if cur_len > g0_max {
                        g0_max = cur_len;
                    }
                    cur_bit = 1;
                } else {
                    if cur_len > g1_max {
                        g1_max = cur_len;
                    }
                    cur_bit = 0;
                }
                cur_len = 0;
            }
        }
    }

    if rem_bits > 0 {
        let word = limbs[full_words];
        for i in 0..rem_bits {
            let b = (word >> i) & 1;
            if b == cur_bit {
                cur_len += 1;
            } else {
                if cur_bit == 0 {
                    if cur_len > g0_max {
                        g0_max = cur_len;
                    }
                } else if cur_len > g1_max {
                    g1_max = cur_len;
                }
                cur_bit = b;
                cur_len = 1;
            }
        }
    }
    // Flush final run (must end with MSB = 1)
    let g_top1 = if cur_bit == 1 {
        if cur_len > g1_max {
            g1_max = cur_len;
        }
        cur_len
    } else {
        if cur_len > g0_max {
            g0_max = cur_len;
        }
        0
    };

    // Count g_top0: if g_top1 == 1, count contiguous zeros immediately below MSB (bit w_m - 2 downwards)
    let mut g_top0 = 0usize;
    if w_m >= 2 && g_top1 == 1 {
        let mut idx = w_m - 2;
        loop {
            let b = (limbs[idx / 64] >> (idx % 64)) & 1;
            if b == 0 {
                g_top0 += 1;
            } else {
                break;
            }
            if idx == 0 {
                break;
            }
            idx -= 1;
        }
    }

    // Count g_bot0: maximum 0-run starting anywhere in bottom 128 bits, or zeros right above bit 0
    let mut g_bot0 = 0usize;
    if w_m >= 2 {
        let mut idx = 1usize;
        while idx < w_m && ((limbs[idx / 64] >> (idx % 64)) & 1) == 0 {
            g_bot0 += 1;
            idx += 1;
        }
    }

    (g0_max, g1_max, g_top1, g_top0, g_bot0)
}

/// Tests whether `limbs` (of bit-length w_m) equals ANY generalized periodic staircase
/// 2^w_m - sum_{j=1}^{k-1} 2^(j*m) + C with k >= 3, m >= 3, w_m = k*m + r (0 <= r < m), 1 <= C < 2^(m-1).
fn is_periodic_staircase(limbs: &[u64], w_m: usize, g_top1: usize) -> Option<(usize, usize, usize)> {
    if w_m < 9 || g_top1 < 2 || g_top1 >= w_m - 2 {
        return None;
    }
    let pos_z1 = w_m - 1 - g_top1;
    if pos_z1 < 6 {
        return None;
    }
    let mut idx = pos_z1 - 1;
    let mut ones_between = 0usize;
    let pos_z2 = loop {
        let b = (limbs[idx / 64] >> (idx % 64)) & 1;
        if b == 0 {
            break Some(idx);
        }
        ones_between += 1;
        if idx == 0 {
            break None;
        }
        idx -= 1;
    }?;
    let m = ones_between + 1;
    if m < 3 || pos_z1 % m != 0 {
        return None;
    }
    let k = pos_z1 / m + 1;
    if k < 3 {
        return None;
    }
    let r = w_m - k * m;
    if r >= m {
        return None;
    }
    for bit in m..pos_z2 {
        let expected = if bit >= 2 * m && bit % m == 0 { 0 } else { 1 };
        let actual = ((limbs[bit / 64] >> (bit % 64)) & 1) as usize;
        if actual != expected {
            return None;
        }
    }
    let top_c_bit = (limbs[(m - 1) / 64] >> ((m - 1) % 64)) & 1;
    if top_c_bit != 0 {
        return None;
    }
    Some((k, m, r))
}

#[derive(Clone, Copy)]
struct WindowAccum {
    m_lo: usize,
    m_hi: usize,
    count: usize,
    min_z_ratio: f64,
    min_z_m: usize,
    min_z_val: usize,
    min_z_w: usize,
    sum_z_ratio: f64,
    min_naf_ratio: f64,
    min_naf_m: usize,
    min_naf_val: usize,
    min_naf_w: usize,
    sum_naf_ratio: f64,
    max_g0: usize,
    max_g0_m: usize,
    max_g1: usize,
    max_g1_m: usize,
    max_g_over_lgw: f64,
    max_g_over_lgw_m: usize,
}

impl WindowAccum {
    fn new(m_lo: usize, m_hi: usize) -> Self {
        Self {
            m_lo,
            m_hi,
            count: 0,
            min_z_ratio: 10.0,
            min_z_m: 0,
            min_z_val: 0,
            min_z_w: 0,
            sum_z_ratio: 0.0,
            min_naf_ratio: 10.0,
            min_naf_m: 0,
            min_naf_val: 0,
            min_naf_w: 0,
            sum_naf_ratio: 0.0,
            max_g0: 0,
            max_g0_m: 0,
            max_g1: 0,
            max_g1_m: 0,
            max_g_over_lgw: 0.0,
            max_g_over_lgw_m: 0,
        }
    }

    fn update(&mut self, m: usize, w_m: usize, z: usize, naf: usize, g0: usize, g1: usize) {
        if m < self.m_lo || m > self.m_hi {
            return;
        }
        self.count += 1;
        let zr = (z as f64) / (w_m as f64);
        let nr = (naf as f64) / (w_m as f64);
        self.sum_z_ratio += zr;
        self.sum_naf_ratio += nr;
        if zr < self.min_z_ratio {
            self.min_z_ratio = zr;
            self.min_z_m = m;
            self.min_z_val = z;
            self.min_z_w = w_m;
        }
        if nr < self.min_naf_ratio {
            self.min_naf_ratio = nr;
            self.min_naf_m = m;
            self.min_naf_val = naf;
            self.min_naf_w = w_m;
        }
        if g0 > self.max_g0 {
            self.max_g0 = g0;
            self.max_g0_m = m;
        }
        if g1 > self.max_g1 {
            self.max_g1 = g1;
            self.max_g1_m = m;
        }
        if w_m >= 4 {
            let lgw = (w_m as f64).log2();
            let gmax = g0.max(g1) as f64;
            let rat = gmax / lgw;
            if rat > self.max_g_over_lgw {
                self.max_g_over_lgw = rat;
                self.max_g_over_lgw_m = m;
            }
        }
    }
}

fn main() {
    let t0 = Instant::now();
    let max_m = 50_000usize;

    println!("=== TRACK M2: EXHAUSTIVE FULL-PRECISION 3^M SCAN (M = 1..{}) ===", max_m);

    let mut cur: Vec<u64> = vec![3u64]; // 3^1
    let mut nxt: Vec<u64> = Vec::new();

    let mut windows = [
        WindowAccum::new(20, 1_000),
        WindowAccum::new(1_001, 10_000),
        WindowAccum::new(10_001, 25_000),
        WindowAccum::new(25_001, 50_000),
        WindowAccum::new(100, 50_000),
        WindowAccum::new(1_000, 50_000),
    ];

    let mut small_naf: Vec<(usize, usize, usize)> = Vec::new();
    let mut top1_records: Vec<(usize, usize, usize)> = Vec::new();
    let mut top0_records: Vec<(usize, usize, usize)> = Vec::new();
    let mut gmax_records: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut staircase_hits: Vec<(usize, usize, usize, usize)> = Vec::new();

    let mut best_top1 = 0usize;
    let mut best_top0 = 0usize;
    let mut best_gmax = 0usize;

    for m in 1..=max_m {
        mul3_limbs(&cur, &mut nxt);
        let w_m = bit_len_limbs(&cur);
        let pop = popcount_limbs(&cur);
        let z = w_m - pop;
        let naf = xor_popcount_limbs(&cur, &nxt);
        let (g0, g1, g_top1, g_top0, _g_bot0) = run_stats_limbs(&cur, w_m);

        if m >= 5 {
            assert!(
                naf >= 4,
                "Theorem N1 violated at M={}: w_pm(3^M) = {} < 4!",
                m,
                naf
            );
        }
        if naf <= 12 {
            small_naf.push((m, w_m, naf));
        }

        if g_top1 > best_top1 {
            best_top1 = g_top1;
            top1_records.push((m, w_m, g_top1));
        }
        if g_top0 > best_top0 {
            best_top0 = g_top0;
            top0_records.push((m, w_m, g_top0));
        }
        let gm = g0.max(g1);
        if gm > best_gmax {
            best_gmax = gm;
            gmax_records.push((m, w_m, g0, g1));
        }

        if let Some((k, bm, r)) = is_periodic_staircase(&cur, w_m, g_top1) {
            staircase_hits.push((m, k, bm, r));
        }

        for win in &mut windows {
            win.update(m, w_m, z, naf, g0, g1);
        }

        std::mem::swap(&mut cur, &mut nxt);
    }

    println!(
        "  Completed exact full-precision scan M = 1..{} (max bit_len = 79,249) in {:.3}s.",
        max_m,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  Periodic negative-borrow staircase hits (k >= 3, m >= 3, 1 <= C < 2^(m-1)) across M = 1..50,000: {} hits {:?}\n",
        staircase_hits.len(),
        staircase_hits
    );

    println!("  All M in [1..50,000] with w_pm(3^M) <= 12:");
    for &(m, w_m, naf) in &small_naf {
        println!("    M = {:5}, W_M = {:5}, w_pm(3^M) = {:2} (density = {:.4})", m, w_m, naf, naf as f64 / w_m as f64);
    }

    println!("\n  Windowed Density & Run-Length Summary (M = 20..50,000):");
    for win in &windows {
        println!(
            "    M in [{:5}..{:5}]: min z/W = {:.5} (M={}, z={}/{}) | mean z/W = {:.5} | min w_pm/W = {:.5} (M={}, w_pm={}/{}) | mean w_pm/W = {:.5} | max g0 = {} (M={}), max g1 = {} (M={}), max g_max/lg(W) = {:.3} (M={})",
            win.m_lo,
            win.m_hi,
            win.min_z_ratio,
            win.min_z_m,
            win.min_z_val,
            win.min_z_w,
            win.sum_z_ratio / (win.count as f64),
            win.min_naf_ratio,
            win.min_naf_m,
            win.min_naf_val,
            win.min_naf_w,
            win.sum_naf_ratio / (win.count as f64),
            win.max_g0,
            win.max_g0_m,
            win.max_g1,
            win.max_g1_m,
            win.max_g_over_lgw,
            win.max_g_over_lgw_m
        );
    }

    println!("\n  Record Leading 1-Runs g_top1(3^M) (3^M closest to 2^W from below — T5 requires m ~ sqrt(W lg W)):");
    for &(m, w_m, g1) in &top1_records {
        let t5_req = ((w_m as f64) * (w_m as f64).max(2.0).log2()).sqrt();
        println!("    M = {:5}, W_M = {:5}: g_top1 = {:2} (vs sqrt(W lg W) = {:6.1})", m, w_m, g1, t5_req);
    }

    println!("\n  Record Second-Bit 0-Runs g_top0(3^M) (3^M closest to 2^(W-1) from above — log_2(3) convergents):");
    for &(m, w_m, g0) in &top0_records {
        println!("    M = {:5}, W_M = {:5}: g_top0 = {:2}", m, w_m, g0);
    }

    println!("\n  Record Interior Max Run-Length Champions g_max(3^M) = max(g_0, g_1) across M = 1..50,000:");
    for &(m, w_m, g0, g1) in &gmax_records {
        let lgw = (w_m as f64).max(2.0).log2();
        let t5_req = ((w_m as f64) * lgw).sqrt();
        println!(
            "    M = {:5}, W_M = {:5}: g0 = {:2}, g1 = {:2}, g_max = {:2} ({:.3} * log_2 W_M, vs sqrt(W lg W) = {:6.1})",
            m,
            w_m,
            g0,
            g1,
            g0.max(g1),
            (g0.max(g1) as f64) / lgw,
            t5_req
        );
    }

    // PART 2: Exact u128 2-adic tail certificate up to M = 100,000,000 (W up to 158,496,250)!
    let t1 = Instant::now();
    let max_m_tail: u64 = 100_000_000;
    let mut p128: u128 = 3;
    let mut min_tail128: u128 = u128::MAX;
    let mut min_tail128_m: u64 = 0;
    let mut min_neg_tail128: u128 = u128::MAX;
    let mut min_neg_tail128_m: u64 = 0;
    let mut min_tail64: u64 = u64::MAX;
    let mut min_tail64_m: u64 = 0;
    let mut hits_64_le_24 = 0u64;
    let mut hits_128_le_80 = 0u64;

    for m in 1..=max_m_tail {
        if m >= 60 {
            let p64 = p128 as u64;
            if p64 < min_tail64 {
                min_tail64 = p64;
                min_tail64_m = m;
            }
            if p64 <= (1u64 << 24) {
                hits_64_le_24 += 1;
            }
        }
        if m >= 100 {
            if p128 < min_tail128 {
                min_tail128 = p128;
                min_tail128_m = m;
            }
            let neg = p128.wrapping_neg();
            if neg < min_neg_tail128 {
                min_neg_tail128 = neg;
                min_neg_tail128_m = m;
            }
            if p128 <= (1u128 << 80) || neg <= (1u128 << 80) {
                hits_128_le_80 += 1;
            }
        }
        p128 = p128.wrapping_mul(3);
    }

    println!(
        "\n=== PART 2: EXACT u128 2-ADIC TAIL CERTIFICATE FOR M = 1..{} (W <= 158,496,250) [{:.3}s] ===",
        max_m_tail,
        t1.elapsed().as_secs_f64()
    );
    println!(
        "  For M in [60..10^8]: min (3^M mod 2^64)  = {} (2^{:.2}) at M = {} | hits <= 2^24: {}",
        min_tail64,
        (min_tail64 as f64).log2(),
        min_tail64_m,
        hits_64_le_24
    );
    println!(
        "  For M in [100..10^8]: min (3^M mod 2^128) = {} (2^{:.2}) at M = {}",
        min_tail128,
        (min_tail128 as f64).log2(),
        min_tail128_m
    );
    println!(
        "  For M in [100..10^8]: min (-3^M mod 2^128)= {} (2^{:.2}) at M = {} | hits |C| <= 2^80 (m >= 128): {}",
        min_neg_tail128,
        (min_neg_tail128 as f64).log2(),
        min_neg_tail128_m,
        hits_128_le_80
    );
}
