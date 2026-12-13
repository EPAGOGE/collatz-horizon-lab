use std::thread;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
struct U1024([u64; 18]);

impl U1024 {
    fn from_u128(v: u128) -> Self {
        let mut arr = [0u64; 18];
        arr[0] = v as u64;
        arr[1] = (v >> 64) as u64;
        U1024(arr)
    }

    fn to_u128(&self) -> u128 {
        (self.0[0] as u128) | ((self.0[1] as u128) << 64)
    }

    fn square_words(&self, words: usize) -> Self {
        let mut out = [0u64; 18];
        for i in 0..words {
            let a = self.0[i] as u128;
            if a == 0 {
                continue;
            }
            let mut carry = 0u128;
            for j in 0..words {
                if i + j >= 18 {
                    break;
                }
                let prod = a * (self.0[j] as u128) + (out[i + j] as u128) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            let mut k = i + words;
            while carry > 0 && k < 18 {
                let s = (out[k] as u128) + carry;
                out[k] = s as u64;
                carry = s >> 64;
                k += 1;
            }
        }
        U1024(out)
    }

    fn bit_len(&self) -> u32 {
        for i in (0..18).rev() {
            if self.0[i] != 0 {
                return (i as u32) * 64 + (64 - self.0[i].leading_zeros());
            }
        }
        0
    }

    fn popcount(&self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }

    fn zeros(&self) -> u32 {
        let bl = self.bit_len();
        if bl == 0 { 0 } else { bl - self.popcount() }
    }

    fn shr(&self, shift: u32) -> Self {
        let word_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        let mut out = [0u64; 18];
        for i in 0..(18usize.saturating_sub(word_shift)) {
            let mut v = self.0[i + word_shift] >> bit_shift;
            if bit_shift > 0 && i + word_shift + 1 < 18 {
                v |= self.0[i + word_shift + 1] << (64 - bit_shift);
            }
            out[i] = v;
        }
        U1024(out)
    }

    fn shl(&self, shift: u32) -> Self {
        let word_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        let mut out = [0u64; 18];
        for i in word_shift..18 {
            let mut v = self.0[i - word_shift] << bit_shift;
            if bit_shift > 0 && i > word_shift {
                v |= self.0[i - word_shift - 1] >> (64 - bit_shift);
            }
            out[i] = v;
        }
        U1024(out)
    }

    fn sub(&self, rhs: &Self) -> Self {
        let mut out = [0u64; 18];
        let mut borrow = 0i128;
        for i in 0..18 {
            let diff = (self.0[i] as i128) - (rhs.0[i] as i128) - borrow;
            if diff < 0 {
                out[i] = (diff + (1i128 << 64)) as u64;
                borrow = 1;
            } else {
                out[i] = diff as u64;
                borrow = 0;
            }
        }
        U1024(out)
    }

    fn cmp_val(&self, rhs: &Self) -> std::cmp::Ordering {
        for i in (0..18).rev() {
            if self.0[i] != rhs.0[i] {
                return self.0[i].cmp(&rhs.0[i]);
            }
        }
        std::cmp::Ordering::Equal
    }
}

fn mask_w(w: u32) -> u128 {
    if w >= 128 { u128::MAX } else { (1u128 << w) - 1 }
}

fn in_sw(a: u128, w: u32) -> bool {
    if (a & 1) == 0 { return false; }
    let lo = 1u128 << (w - 1);
    if w == 128 {
        a > lo
    } else {
        a > lo && a < (1u128 << w)
    }
}

fn inv_mod_u128(a: u128) -> u128 {
    debug_assert!(a & 1 == 1);
    let mut x = 1u128;
    for _ in 0..7 {
        x = x.wrapping_mul(2u128.wrapping_sub(a.wrapping_mul(x)));
    }
    x
}

fn hensel_root_2k(y: &U1024, w: u32, k: u32) -> u128 {
    let mut a: u128 = 1;
    let mut m: u32 = 2;
    while m < w {
        let next_m = (2 * m - 1).min(w);
        let mut p = U1024::from_u128(a);
        for step in 0..k {
            let words = ((2usize << step) * 2).min(8);
            p = p.square_words(words.max(2));
        }
        let diff = y.sub(&p).shr(m + k).to_u128();
        let mut a_pow = a;
        for _ in 0..k {
            a_pow = a_pow.wrapping_mul(a_pow);
        }
        let deriv = a_pow.wrapping_mul(inv_mod_u128(a));
        let delta = diff.wrapping_mul(inv_mod_u128(deriv));
        let delta_bits = next_m - m;
        let delta_masked = delta & mask_w(delta_bits);
        a |= delta_masked << m;
        m = next_m;
    }
    a &= mask_w(w);
    let half = 1u128 << (w - 1);
    if a < half {
        if w == 128 {
            0u128.wrapping_sub(a)
        } else {
            (1u128 << w) - a
        }
    } else {
        a
    }
}

fn iroot_2k(target: &U1024, w: u32, k: u32) -> u128 {
    let mut ans: u128 = 0;
    for bit in (0..w).rev() {
        let cand = ans | (1u128 << bit);
        let mut p = U1024::from_u128(cand);
        for step in 0..k {
            let words = ((2usize << step)).min(8);
            p = p.square_words(words.max(2));
        }
        if p.cmp_val(target) != std::cmp::Ordering::Greater {
            ans = cand;
        }
    }
    ans
}

fn eval_powers(a: u128) -> (u32, u32, u32) {
    let u0 = U1024::from_u128(a);
    let u1 = u0.square_words(2);
    let u2 = u1.square_words(4);
    let u3 = u2.square_words(8);
    (u1.zeros(), u2.zeros(), u3.zeros())
}

struct BestTracker {
    best_z: [u32; 4],
    best_a: [u128; 4],
    best_src: [&'static str; 4],
}

impl BestTracker {
    fn new() -> Self {
        BestTracker {
            best_z: [u32::MAX; 4],
            best_a: [0; 4],
            best_src: ["none"; 4],
        }
    }
    fn check(&mut self, a: u128, w: u32, src: &'static str) {
        if !in_sw(a, w) {
            return;
        }
        let (z2, z4, z8) = eval_powers(a);
        if z2 < self.best_z[1] {
            self.best_z[1] = z2;
            self.best_a[1] = a;
            self.best_src[1] = src;
        }
        if z4 < self.best_z[2] {
            self.best_z[2] = z4;
            self.best_a[2] = a;
            self.best_src[2] = src;
        }
        if z8 < self.best_z[3] {
            self.best_z[3] = z8;
            self.best_a[3] = a;
            self.best_src[3] = src;
        }
    }
    fn merge(&mut self, other: &BestTracker) {
        for idx in 1..=3 {
            if other.best_z[idx] < self.best_z[idx] {
                self.best_z[idx] = other.best_z[idx];
                self.best_a[idx] = other.best_a[idx];
                self.best_src[idx] = other.best_src[idx];
            }
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn next_u128(&mut self) -> u128 {
        (self.next() as u128) | ((self.next() as u128) << 64)
    }
}

fn run_adversary_for_w(w: u32) {
    let t0 = Instant::now();
    let mut tracker = BestTracker::new();

    {
        let test_a = (1u128 << (w - 1)) | 0x12345679u128.min(mask_w(w - 1)) | 1;
        for k in 1..=3u32 {
            let mut p = U1024::from_u128(test_a);
            for step in 0..k {
                p = p.square_words((2usize << step).max(2));
            }
            let rec = hensel_root_2k(&p, w, k);
            assert_eq!(rec, test_a, "Hensel failed at W={}, K={}", w, k);
        }
    }

    for k in 1..=3u32 {
        let src = match k {
            1 => "hensel_A2",
            2 => "hensel_A4",
            _ => "hensel_A8",
        };
        let base_top = U1024::from_u128(1).shl(w + k);
        let sub_low = U1024::from_u128((1u128 << (k + 2)) - 1);
        let y_base = base_top.sub(&sub_low);

        let a0 = hensel_root_2k(&y_base, w, k);
        tracker.check(a0, w, src);

        let hi_pos = w + k;
        for p1 in (k + 2)..hi_pos {
            let y1 = y_base.sub(&U1024::from_u128(1).shl(p1));
            let a1 = hensel_root_2k(&y1, w, k);
            tracker.check(a1, w, src);
            for p2 in (p1 + 1)..hi_pos {
                let y2 = y1.sub(&U1024::from_u128(1).shl(p2));
                let a2 = hensel_root_2k(&y2, w, k);
                tracker.check(a2, w, src);
            }
        }
        let mut rng = Rng(0x9E3779B97F4A7C15 ^ ((w as u64) << 8) ^ (k as u64));
        let span = (hi_pos - (k + 2)) as u64;
        if span >= 4 {
            for _ in 0..15_000 {
                let mut y = y_base;
                let nz = 3 + (rng.next() % 3);
                let mut used = 0u128;
                for _ in 0..nz {
                    let off = (rng.next() % span) as u32;
                    if off < 128 && (used & (1u128 << off)) == 0 {
                        used |= 1u128 << off;
                        y = y.sub(&U1024::from_u128(1).shl(k + 2 + off));
                    }
                }
                let a = hensel_root_2k(&y, w, k);
                tracker.check(a, w, src);
            }
        }
    }

    for k in 1..=3u32 {
        let src = match k {
            1 => "arch_top_A2",
            2 => "arch_top_A4",
            _ => "arch_top_A8",
        };
        let deg = 1u32 << k;
        for n in (deg * (w - 1) + 1)..=(deg * w) {
            let full = U1024::from_u128(1).shl(n).sub(&U1024::from_u128(1));
            let r0 = iroot_2k(&full, w, k);
            for d in -2..=2i32 {
                let cand = if d < 0 { r0.wrapping_sub((-d) as u128) } else { r0.wrapping_add(d as u128) } | 1;
                tracker.check(cand, w, src);
            }
            let win = (w + k).min(n - 1);
            for j1 in 1..win {
                let t1 = full.sub(&U1024::from_u128(1).shl(n - 1 - j1));
                let r1 = iroot_2k(&t1, w, k);
                tracker.check(r1 | 1, w, src);
                tracker.check((r1.wrapping_sub(1)) | 1, w, src);
                if j1 < 48 {
                    for j2 in (j1 + 1)..win.min(64) {
                        let t2 = t1.sub(&U1024::from_u128(1).shl(n - 1 - j2));
                        let r2 = iroot_2k(&t2, w, k);
                        tracker.check(r2 | 1, w, src);
                        tracker.check((r2.wrapping_sub(1)) | 1, w, src);
                    }
                }
            }
        }
    }

    {
        let w_lo = w / 2;
        let w_hi = w - w_lo;
        for k in 1..=3u32 {
            let src = match k {
                1 => "mitm_split_A2",
                2 => "mitm_split_A4",
                _ => "mitm_split_A8",
            };
            let deg = 1u32 << k;
            let mut lows = Vec::with_capacity(512);
            if w_lo >= 4 {
                let base_top = U1024::from_u128(1).shl(w_lo + k);
                let sub_low = U1024::from_u128((1u128 << (k + 2)) - 1);
                let y_base = base_top.sub(&sub_low);
                let push_both = |v: u128, vec: &mut Vec<u128>| {
                    let m = mask_w(w_lo);
                    vec.push(v & m);
                    vec.push(((1u128 << w_lo) - (v & m)) & m);
                };
                push_both(hensel_root_2k(&y_base, w_lo, k), &mut lows);
                for p1 in (k + 2)..(w_lo + k) {
                    let y1 = y_base.sub(&U1024::from_u128(1).shl(p1));
                    push_both(hensel_root_2k(&y1, w_lo, k), &mut lows);
                    for p2 in (p1 + 1)..(w_lo + k).min(k + 24) {
                        let y2 = y1.sub(&U1024::from_u128(1).shl(p2));
                        push_both(hensel_root_2k(&y2, w_lo, k), &mut lows);
                    }
                }
            }
            let mut highs = Vec::with_capacity(512);
            for n in (deg * (w - 1) + 1)..=(deg * w) {
                let full = U1024::from_u128(1).shl(n).sub(&U1024::from_u128(1));
                let r0 = iroot_2k(&full, w, k) >> w_lo;
                for d in -2..=2i32 {
                    let h = if d < 0 { r0.wrapping_sub((-d) as u128) } else { r0.wrapping_add(d as u128) };
                    if h >= (1u128 << (w_hi - 1)) && h < (1u128 << w_hi) {
                        highs.push(h);
                    }
                }
                for j1 in 1..w_hi.min(32) {
                    let t1 = full.sub(&U1024::from_u128(1).shl(n - 1 - j1));
                    let r1 = iroot_2k(&t1, w, k) >> w_lo;
                    if r1 >= (1u128 << (w_hi - 1)) && r1 < (1u128 << w_hi) {
                        highs.push(r1);
                    }
                    if r1 > (1u128 << (w_hi - 1)) {
                        highs.push(r1 - 1);
                    }
                }
            }
            highs.sort_unstable();
            highs.dedup();
            lows.sort_unstable();
            lows.dedup();
            for &h in &highs {
                let hi_part = h << w_lo;
                for &l in &lows {
                    tracker.check(hi_part | l, w, src);
                }
            }
        }
    }

    {
        let mut seeds_c: Vec<u128> = (1..2048u128).step_by(2).collect();
        seeds_c.extend_from_slice(&[2505, 5221, 11309, 19637, 44491, 90773, 181549, 2965685]);
        for r in 3..=64u32 {
            for k in 1..=3u32 {
                let p2 = U1024::from_u128(1).shl(r);
                let rt = iroot_2k(&p2, 64, k);
                for d in -5..=5i32 {
                    let c = if d < 0 { rt.wrapping_sub((-d) as u128) } else { rt.wrapping_add(d as u128) } | 1;
                    if c > 0 && c < (1u128 << 64) {
                        seeds_c.push(c);
                    }
                }
            }
        }
        seeds_c.sort_unstable();
        seeds_c.dedup();

        for &c in &seeds_c {
            let cb = 128 - c.leading_zeros();
            if cb >= w {
                if cb == w {
                    tracker.check(c, w, "fold_rn");
                }
                continue;
            }
            let rem = w - cb;
            for m in rem.saturating_sub(2)..=(rem + 1).min(126) {
                if m == 0 { continue; }
                if let Some(p1) = c.checked_mul((1u128 << m) + 1) {
                    tracker.check(p1, w, "fold_binom");
                }
                if let Some(p2) = c.checked_mul((1u128 << m) - 1) {
                    tracker.check(p2, w, "fold_binom");
                }
                for s in 1..m {
                    if m > 64 && (s > 12 && s + 12 < m && (s < m/2 - 4 || s > m/2 + 4)) {
                        continue;
                    }
                    let bm = 1u128 << m;
                    let bs = 1u128 << s;
                    for &f in &[bm + bs + 1, bm + bs - 1, bm - bs + 1, bm - bs - 1] {
                        if let Some(prod) = c.checked_mul(f) {
                            tracker.check(prod, w, "fold_trinom");
                        }
                    }
                }
            }
            for s in 1..=24u32 {
                let mut geom = 1u128;
                let mut cur = s;
                while cur < 127 {
                    geom |= 1u128 << cur;
                    if let Some(prod) = c.checked_mul(geom) {
                        if in_sw(prod, w) {
                            tracker.check(prod, w, "fold_geom");
                        }
                    }
                    if let Some(prod) = c.checked_mul(geom.wrapping_sub(2)) {
                        if in_sw(prod, w) {
                            tracker.check(prod, w, "fold_geom");
                        }
                    }
                    cur += s;
                }
            }
        }
    }

    let seed_starts = [tracker.best_a[1], tracker.best_a[2], tracker.best_a[3]];
    let n_threads = 8usize;
    let mut handles = Vec::new();
    for tid in 0..n_threads {
        handles.push(thread::spawn(move || {
            let mut local = BestTracker::new();
            let mut rng = Rng(0xD1B54A32D192ED03 ^ ((w as u64) * 1337) ^ (tid as u64 * 99991));
            let target_idx = if tid < 2 { 1 } else if tid < 6 { 2 } else { 3 };
            let restarts = 40usize;
            let steps_per_restart = 1200usize;

            for r in 0..restarts {
                let mut cur_a = if r < 3 && in_sw(seed_starts[target_idx - 1], w) {
                    let base = seed_starts[target_idx - 1];
                    if r == 0 {
                        base
                    } else {
                        let bit = 1 + (rng.next() as u32 % (w - 2));
                        base ^ (1u128 << bit)
                    }
                } else {
                    let raw = rng.next_u128() & mask_w(w - 1);
                    (1u128 << (w - 1)) | raw | 1
                };
                local.check(cur_a, w, "sa_descent");
                let (z2, z4, z8) = eval_powers(cur_a);
                let mut cur_cost = match target_idx { 1 => z2, 2 => z4, _ => z8 };

                for step in 0..steps_per_restart {
                    let mode = rng.next() % 3;
                    let b1 = 1 + (rng.next() as u32 % (w - 2));
                    let cand = if mode == 0 {
                        cur_a ^ (1u128 << b1)
                    } else if mode == 1 {
                        let b2 = 1 + (rng.next() as u32 % (w - 2));
                        cur_a ^ (1u128 << b1) ^ (1u128 << b2)
                    } else {
                        if (rng.next() & 1) == 0 {
                            cur_a.wrapping_add(1u128 << b1)
                        } else {
                            cur_a.wrapping_sub(1u128 << b1)
                        }
                    };
                    if !in_sw(cand, w) {
                        continue;
                    }
                    let (nz2, nz4, nz8) = eval_powers(cand);
                    if nz2 < local.best_z[1] { local.best_z[1] = nz2; local.best_a[1] = cand; local.best_src[1] = "sa_descent"; }
                    if nz4 < local.best_z[2] { local.best_z[2] = nz4; local.best_a[2] = cand; local.best_src[2] = "sa_descent"; }
                    if nz8 < local.best_z[3] { local.best_z[3] = nz8; local.best_a[3] = cand; local.best_src[3] = "sa_descent"; }

                    let new_cost = match target_idx { 1 => nz2, 2 => nz4, _ => nz8 };
                    let accept = if new_cost <= cur_cost {
                        true
                    } else {
                        let diff = new_cost - cur_cost;
                        let temp_inv = 2 + (step as u32 * 8) / (steps_per_restart as u32);
                        diff <= 3 && (rng.next() % (1u64 << (diff * temp_inv).min(30))) == 0
                    };
                    if accept {
                        cur_a = cand;
                        cur_cost = new_cost;
                    }
                }
            }
            local
        }));
    }
    for h in handles {
        let loc = h.join().unwrap();
        tracker.merge(&loc);
    }

    let a2_best = U1024::from_u128(tracker.best_a[1]).square_words(2);
    let a4_best = U1024::from_u128(tracker.best_a[2]).square_words(2).square_words(4);

    println!(
        "W={:3} ({:4.1}s) | A^2: z={:3} ({:.3}W, len={}, src={}) | A^4: z={:3} ({:.3}W, len={}, src={}) | A^8: z={:3} ({:.3}W, src={})",
        w,
        t0.elapsed().as_secs_f64(),
        tracker.best_z[1],
        (tracker.best_z[1] as f64) / (w as f64),
        a2_best.bit_len(),
        tracker.best_src[1],
        tracker.best_z[2],
        (tracker.best_z[2] as f64) / (w as f64),
        a4_best.bit_len(),
        tracker.best_src[2],
        tracker.best_z[3],
        (tracker.best_z[3] as f64) / (w as f64),
        tracker.best_src[3],
    );
    println!(
        "      best A(A^2)=0x{:x} | best A(A^4)=0x{:x}",
        tracker.best_a[1], tracker.best_a[2]
    );
}

fn main() {
    println!("=== TRACK 1 LARGE-W ADVERSARIAL TRUTH TEST ON z(A^2), z(A^4), z(A^8) ===");
    println!("Shannon entropy predictions: z(A^2) ~ 0.220*W | z(A^4) ~ 0.858*W | z(A^8) ~ 2.360*W\n");
    for &w in &[16u32, 20, 22, 25, 32, 40, 48, 64, 96, 128] {
        run_adversary_for_w(w);
    }
}
