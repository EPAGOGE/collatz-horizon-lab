use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigU {
    limbs: Vec<u64>,
}

impl BigU {
    fn zero() -> Self {
        Self { limbs: vec![] }
    }

    fn trim(&mut self) {
        while let Some(&0) = self.limbs.last() {
            self.limbs.pop();
        }
    }

    fn bit_len(&self) -> usize {
        if let Some(&last) = self.limbs.last() {
            (self.limbs.len() - 1) * 64 + (64 - last.leading_zeros() as usize)
        } else {
            0
        }
    }

    fn popcount(&self) -> usize {
        self.limbs.iter().map(|x| x.count_ones() as usize).sum()
    }

    fn get_bit(&self, idx: usize) -> bool {
        let limb = idx / 64;
        let bit = idx % 64;
        if limb >= self.limbs.len() {
            false
        } else {
            ((self.limbs[limb] >> bit) & 1) != 0
        }
    }

    fn set_bit(&mut self, idx: usize, val: bool) {
        let limb = idx / 64;
        let bit = idx % 64;
        if limb >= self.limbs.len() {
            if !val {
                return;
            }
            self.limbs.resize(limb + 1, 0);
        }
        if val {
            self.limbs[limb] |= 1u64 << bit;
        } else {
            self.limbs[limb] &= !(1u64 << bit);
            self.trim();
        }
    }

    fn flip_bit(&mut self, idx: usize) {
        let cur = self.get_bit(idx);
        self.set_bit(idx, !cur);
    }

    fn all_ones(w: usize) -> Self {
        let full = w / 64;
        let rem = w % 64;
        let mut limbs = vec![u64::MAX; full];
        if rem > 0 {
            limbs.push((1u64 << rem) - 1);
        }
        Self { limbs }
    }

    fn square(&self) -> Self {
        let n = self.limbs.len();
        if n == 0 {
            return Self::zero();
        }
        let mut res = vec![0u64; 2 * n];
        for i in 0..n {
            let mut carry: u128 = 0;
            let xi = self.limbs[i] as u128;
            for j in 0..n {
                let prod = xi * (self.limbs[j] as u128) + (res[i + j] as u128) + carry;
                res[i + j] = prod as u64;
                carry = prod >> 64;
            }
            let mut k = i + n;
            while carry > 0 {
                let sum = (res[k] as u128) + carry;
                res[k] = sum as u64;
                carry = sum >> 64;
                k += 1;
            }
        }
        let mut out = Self { limbs: res };
        out.trim();
        out
    }

    fn to_bin_string(&self) -> String {
        let bl = self.bit_len();
        if bl == 0 {
            return "0".to_string();
        }
        let mut s = String::with_capacity(bl);
        for i in (0..bl).rev() {
            s.push(if self.get_bit(i) { '1' } else { '0' });
        }
        s
    }
}

fn eval_tower(y: &BigU, k_max: usize) -> (f64, f64, Vec<(usize, usize)>) {
    let mut cur = y.clone();
    let mut min_d = 1.0f64;
    let mut sum_d = 0.0f64;
    let mut stats = Vec::with_capacity(k_max + 1);
    for j in 0..=k_max {
        let bl = cur.bit_len();
        let ones = cur.popcount();
        let d = (ones as f64) / (bl as f64);
        if d < min_d {
            min_d = d;
        }
        sum_d += d;
        stats.push((ones, bl));
        if j < k_max {
            cur = cur.square();
        }
    }
    (min_d, sum_d, stats)
}

fn eval_tower_fast(y: &BigU, k_max: usize) -> (f64, f64) {
    let mut cur = y.clone();
    let mut min_d = 1.0f64;
    let mut sum_d = 0.0f64;
    for j in 0..=k_max {
        let bl = cur.bit_len();
        let ones = cur.popcount();
        let d = (ones as f64) / (bl as f64);
        if d < min_d {
            min_d = d;
        }
        sum_d += d;
        if j < k_max {
            cur = cur.square();
        }
    }
    (min_d, sum_d)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next() as usize) % bound
    }
    fn next_f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

fn root_all_ones(w: usize, r: usize) -> BigU {
    let mut y = BigU::zero();
    y.set_bit(w - 1, true);
    for b in (1..w - 1).rev() {
        y.set_bit(b, true);
        let mut sq = y.clone();
        for _ in 0..r {
            sq = sq.square();
        }
        let target_bits = (1usize << r) * w - (1usize << (r - 1));
        if sq.bit_len() > target_bits {
            y.set_bit(b, false);
        }
    }
    y.set_bit(0, true);
    y
}

fn greedy_sparse_z(w: usize, k_max: usize, max_zeros: usize) -> (f64, BigU) {
    let mut y = BigU::all_ones(w);
    let (best_min, _best_sum) = eval_tower_fast(&y, k_max);
    let mut best_overall = (best_min, y.clone());

    for _step in 0..max_zeros {
        let mut best_bit = None;
        let mut best_cand = (-1.0f64, -1.0f64);
        for b in 1..(w - 1) {
            if !y.get_bit(b) {
                continue;
            }
            y.set_bit(b, false);
            let mut cur = y.square();
            let mut min_upper = 1.0f64;
            let mut sum_upper = 0.0f64;
            for j in 1..=k_max {
                let d = (cur.popcount() as f64) / (cur.bit_len() as f64);
                if d < min_upper {
                    min_upper = d;
                }
                sum_upper += d;
                if j < k_max {
                    cur = cur.square();
                }
            }
            if (min_upper, sum_upper) > best_cand {
                best_cand = (min_upper, sum_upper);
                best_bit = Some(b);
            }
            y.set_bit(b, true);
        }
        if let Some(b) = best_bit {
            y.set_bit(b, false);
            let (m, _s) = eval_tower_fast(&y, k_max);
            if m > best_overall.0 {
                best_overall = (m, y.clone());
            }
        } else {
            break;
        }
    }
    best_overall
}

fn optimize_large_w(w: usize, k_max: usize, restarts: usize, steps: usize) -> (f64, BigU) {
    let mut rng = Rng(0x9E3779B97F4A7C15 ^ (w as u64 * 131) ^ (k_max as u64 * 997));

    let (greedy_best, greedy_y) = greedy_sparse_z(w, k_max, (w / 2).max(4));
    let mut global_best = greedy_best;
    let mut global_y = greedy_y.clone();

    for r in 0..restarts {
        let mut y = if r == 0 {
            greedy_y.clone()
        } else if r == 1 {
            root_all_ones(w, 1)
        } else if r == 2 && k_max >= 2 {
            root_all_ones(w, 2)
        } else if r % 3 == 0 {
            let mut tmp = BigU::all_ones(w);
            let target_z = ((w as f64).sqrt() * (1.0 + (r % 5) as f64 * 0.5)) as usize;
            for _ in 0..target_z.min(w - 2) {
                let pos = 1 + rng.next_usize((w / 2).max(2) - 1);
                tmp.set_bit(pos, false);
            }
            tmp
        } else if r % 3 == 1 {
            let mut tmp = BigU::all_ones(w);
            let target_z = ((w as f64).sqrt() * (1.0 + (r % 6) as f64 * 0.6)) as usize;
            for _ in 0..target_z.min(w - 2) {
                let pos = 1 + rng.next_usize(w - 2);
                tmp.set_bit(pos, false);
            }
            tmp
        } else {
            let mut tmp = BigU::zero();
            tmp.set_bit(w - 1, true);
            tmp.set_bit(0, true);
            for b in 1..(w - 1) {
                if rng.next_f64() < 0.82 {
                    tmp.set_bit(b, true);
                }
            }
            tmp
        };

        let (mut cur_min, mut cur_sum) = eval_tower_fast(&y, k_max);
        if cur_min > global_best {
            global_best = cur_min;
            global_y = y.clone();
        }

        for s in 0..steps {
            let temp = 0.03 * (1.0 - (s as f64) / (steps as f64)).powi(2) + 0.0002;
            let do_swap = rng.next_usize(3) == 0 && w >= 6;
            if do_swap {
                let b1 = 1 + rng.next_usize(w - 2);
                let b2 = 1 + rng.next_usize(w - 2);
                if b1 == b2 || y.get_bit(b1) == y.get_bit(b2) {
                    continue;
                }
                y.flip_bit(b1);
                y.flip_bit(b2);
                let (nm, ns) = eval_tower_fast(&y, k_max);
                let diff = (nm - cur_min) + 0.02 * (ns - cur_sum) / ((k_max + 1) as f64);
                if diff >= 0.0 || rng.next_f64() < (diff / temp).exp() {
                    cur_min = nm;
                    cur_sum = ns;
                    if nm > global_best {
                        global_best = nm;
                        global_y = y.clone();
                    }
                } else {
                    y.flip_bit(b1);
                    y.flip_bit(b2);
                }
            } else {
                let b = 1 + rng.next_usize(w - 2);
                y.flip_bit(b);
                let (nm, ns) = eval_tower_fast(&y, k_max);
                let diff = (nm - cur_min) + 0.02 * (ns - cur_sum) / ((k_max + 1) as f64);
                if diff >= 0.0 || rng.next_f64() < (diff / temp).exp() {
                    cur_min = nm;
                    cur_sum = ns;
                    if nm > global_best {
                        global_best = nm;
                        global_y = y.clone();
                    }
                } else {
                    y.flip_bit(b);
                }
            }
        }

        loop {
            let mut improved = false;
            for b in 1..(w - 1) {
                y.flip_bit(b);
                let (nm, ns) = eval_tower_fast(&y, k_max);
                if nm > cur_min + 1e-12 || ((nm - cur_min).abs() <= 1e-12 && ns > cur_sum + 1e-12) {
                    cur_min = nm;
                    cur_sum = ns;
                    improved = true;
                    if nm > global_best {
                        global_best = nm;
                        global_y = y.clone();
                    }
                } else {
                    y.flip_bit(b);
                }
            }
            if !improved {
                break;
            }
        }
    }

    (global_best, global_y)
}

fn main() {
    let t0 = Instant::now();
    for &k_max in &[1usize, 2, 3, 4] {
        println!("\n--- K = {} ---", k_max);
        for &w in &[24usize, 28, 36, 48, 64, 96, 128, 192, 256] {
            let (restarts, steps) = if w <= 64 {
                (24, 4000)
            } else if w <= 128 {
                (16, 4000)
            } else if k_max >= 3 {
                (6, 1500)
            } else {
                (10, 3000)
            };
            let (best, by) = optimize_large_w(w, k_max, restarts, steps);
            let (_m, _s, stats) = eval_tower(&by, k_max);
            let d_str: Vec<String> = stats
                .iter()
                .map(|&(o, bl)| format!("{}/{}({:.2}%)", o, bl, 100.0 * o as f64 / bl as f64))
                .collect();
            println!(
                "W={:3} K={}: best_min = {:6.3}% | {}{}",
                w,
                k_max,
                best * 100.0,
                d_str.join(", "),
                if w <= 64 {
                    format!(" | Y={}", by.to_bin_string())
                } else {
                    String::new()
                }
            );
        }
    }
    println!("\nDone in {:.2?}", t0.elapsed());
}
