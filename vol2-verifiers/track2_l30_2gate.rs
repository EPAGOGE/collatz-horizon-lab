// track2_l30_2gate.rs
// High-scale 10-thread 64MB bitset extension of the Cross-Radix 2-Gate Census
// In_Climb(L_1) cap Out_Climb(L_1) inside S_{L_1}^{(3 nmid y)} up to L_1 = 30 (536,870,911 odd worms < 2^30).

use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

#[inline(always)]
fn t_wall(x0: u128) -> u128 {
    let l = 128 - x0.leading_zeros();
    let mut x = x0;
    let mut tail = 0u32;
    while tail < l {
        if x <= 1 {
            return 1;
        }
        let y = 3 * x + 1;
        let g = y.trailing_zeros();
        x = y >> g;
        tail += g;
    }
    x
}

fn main() {
    let t0 = Instant::now();
    let max_l: u32 = 30;
    let max_val: u128 = 1u128 << max_l;
    let total_odds: usize = 1usize << (max_l - 1);
    let words: usize = 1usize << (max_l - 7);
    let n_threads: usize = 10;

    let in1_atomic: Vec<AtomicU64> = (0..words).map(|_| AtomicU64::new(0)).collect();
    thread::scope(|s| {
        let chunk = (total_odds + n_threads - 1) / n_threads;
        for tid in 0..n_threads {
            let s_idx = (tid * chunk).max(1);
            let e_idx = ((tid + 1) * chunk).min(total_odds);
            let in1_ref = &in1_atomic;
            s.spawn(move || {
                for idx in s_idx..e_idx {
                    let x0 = (2 * idx + 1) as u128;
                    let w1 = t_wall(x0);
                    if w1 >= x0 && w1 < max_val {
                        let y_idx = (w1 as usize) >> 1;
                        in1_ref[y_idx >> 6].fetch_or(1u64 << (y_idx & 63), Ordering::Relaxed);
                    }
                }
            });
        }
    });
    let in1: Vec<u64> = in1_atomic.into_iter().map(|a| a.into_inner()).collect();
    eprintln!("Sweep < 2^30 done in {:.2}s", t0.elapsed().as_secs_f64());

    println!("L1 | |S_L1(3nmid)| |    In_1 (%)     |    Out_1 (%)    |  Both (In&Out) |    Expected    |  rho_11  | z-score");
    println!("---+---------------+-----------------+-----------------+----------------+----------------+----------+--------");
    for l1 in 8..=max_l {
        let lo_idx = 1usize << (l1 - 2);
        let hi_idx = 1usize << (l1 - 1);
        let n_odds = hi_idx - lo_idx;
        let parts: Vec<[u64; 4]> = thread::scope(|s| {
            let chunk = (n_odds + n_threads - 1) / n_threads;
            let mut hs = Vec::new();
            for tid in 0..n_threads {
                let si = lo_idx + (tid * chunk).min(n_odds);
                let ei = lo_idx + ((tid + 1) * chunk).min(n_odds);
                let in1_r = &in1;
                hs.push(s.spawn(move || {
                    let mut c = [0u64; 4];
                    for idx in si..ei {
                        let y = (2 * idx + 1) as u64;
                        if y % 3 == 0 {
                            continue;
                        }
                        c[0] += 1;
                        let is_in = ((in1_r[idx >> 6] >> (idx & 63)) & 1) != 0;
                        let is_out = t_wall(y as u128) >= (y as u128);
                        if is_in {
                            c[1] += 1;
                        }
                        if is_out {
                            c[2] += 1;
                        }
                        if is_in && is_out {
                            c[3] += 1;
                        }
                    }
                    c
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut tot = [0u64; 4];
        for p in parts {
            for k in 0..4 {
                tot[k] += p[k];
            }
        }
        let n = tot[0] as f64;
        let pi = tot[1] as f64 / n;
        let po = tot[2] as f64 / n;
        let exp = pi * po * n;
        let rho = if exp > 0.0 { tot[3] as f64 / exp } else { 0.0 };
        let se = (exp * (1.0 - pi) * (1.0 - po)).sqrt();
        let z = if se > 0.0 { (tot[3] as f64 - exp) / se } else { 0.0 };
        println!(
            "{:2} | {:13} | {:8} ({:5.2}%)| {:8} ({:5.2}%)| {:14} | {:14.2} | {:8.5} | {:+7.2}",
            l1,
            tot[0],
            tot[1],
            100.0 * pi,
            tot[2],
            100.0 * po,
            tot[3],
            exp,
            rho,
            z
        );
    }
    eprintln!("All done in {:.2}s", t0.elapsed().as_secs_f64());
}
