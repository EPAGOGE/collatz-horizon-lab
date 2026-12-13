use std::thread;
use std::time::Instant;

fn zeros_u128(x: u128) -> u32 {
    let bl = 128 - x.leading_zeros();
    bl - x.count_ones()
}

fn main() {
    println!("=== TRACK 1: EXHAUSTIVE EVEN-WIDTH (2W) vs ODD-WIDTH (2W-1) SQUARE ZEROS (W=4..30) ===");
    println!(
        "{:>3} | {:>18} | {:>18} | {:>22} | {:>8} | {:>6}",
        "W", "Odd len=2W-1 min", "Even len=2W min", "Near-top u<2^((W+1)/2)", "ThmBound", "Time"
    );
    println!("{}", "-".repeat(92));

    let mut violations = 0usize;

    for w in 4..=30u32 {
        let t0 = Instant::now();
        let lo = (1u64 << (w - 1)) + 1;
        let hi = 1u64 << w;
        let even_thresh_sq = 1u128 << (2 * w - 1);
        let near_top_u2_limit = 1u128 << (w + 1);
        let thm_bound = (((2 * w) as f64 + 0.25).sqrt() - 0.5).ceil() as u32;

        let total_odds = (hi - lo) / 2;
        let n_threads = 8u64;
        let chunk = (total_odds + n_threads - 1) / n_threads;
        let mut handles = Vec::new();

        for tid in 0..n_threads {
            let s_idx = tid * chunk;
            let e_idx = ((tid + 1) * chunk).min(total_odds);
            if s_idx >= e_idx {
                continue;
            }
            handles.push(thread::spawn(move || {
                let mut min_odd = u32::MAX;
                let mut arg_odd = 0u64;
                let mut min_even = u32::MAX;
                let mut arg_even = 0u64;
                let mut min_near = u32::MAX;
                let mut arg_near = 0u64;
                let mut local_viol = 0usize;

                for idx in s_idx..e_idx {
                    let y = lo + 2 * idx;
                    let y2 = (y as u128) * (y as u128);
                    let z = zeros_u128(y2);
                    if y2 < even_thresh_sq {
                        if z < min_odd {
                            min_odd = z;
                            arg_odd = y;
                        }
                    } else {
                        if z < min_even {
                            min_even = z;
                            arg_even = y;
                        }
                        let u = hi - y;
                        let u2 = (u as u128) * (u as u128);
                        if u2 < near_top_u2_limit {
                            if z < min_near {
                                min_near = z;
                                arg_near = y;
                            }
                            if z < thm_bound {
                                local_viol += 1;
                            }
                        }
                    }
                }
                (min_odd, arg_odd, min_even, arg_even, min_near, arg_near, local_viol)
            }));
        }

        let mut g_odd = (u32::MAX, 0u64);
        let mut g_even = (u32::MAX, 0u64);
        let mut g_near = (u32::MAX, 0u64);
        for h in handles {
            let (mo, ao, me, ae, mn, an, lv) = h.join().unwrap();
            if mo < g_odd.0 { g_odd = (mo, ao); }
            if me < g_even.0 { g_even = (me, ae); }
            if mn < g_near.0 { g_near = (mn, an); }
            violations += lv;
        }

        let near_str = if g_near.0 == u32::MAX {
            "empty".to_string()
        } else {
            format!("z={:2} (u={})", g_near.0, hi - g_near.1)
        };

        println!(
            "{:3} | z={:2} (Y={:<9}) | z={:2} (Y={:<9}) | {:>22} | >= {:2}    | {:4.2}s",
            w,
            g_odd.0, g_odd.1,
            g_even.0, g_even.1,
            near_str,
            thm_bound,
            t0.elapsed().as_secs_f64()
        );
    }

    println!("\nNear-top Theorem Violations across all W=4..30: {} (MUST BE 0)", violations);

    println!("\n=== ANATOMY OF EVEN-WIDTH (2W) z(Y^2) <= 8 CHAMPIONS ===");
    for &(w, y) in &[(14u32, 15797u64), (16, 61365), (18, 252757), (20, 980853), (22, 3988309), (24, 16117429)] {
        let hi = 1u64 << w;
        if y <= (1u64 << (w - 1)) || y >= hi { continue; }
        let y2 = (y as u128) * (y as u128);
        let bl = 128 - y2.leading_zeros();
        let z = zeros_u128(y2);
        let u = (hi - y) as u128;
        let q = (u * u) >> (w + 1);
        let r = (u * u) & ((1u128 << (w + 1)) - 1);
        let z_exact = (u - 1 - q).count_ones() + (w + 1 - r.count_ones());
        println!(
            "W={:2}, Y={} (0x{:x}), u=2^W-Y={}, bit_len(Y^2)={}, z(Y^2)={} (formula check={}) | u-1-q=0x{:x} (pop={}), 2^(W+1)-r=0x{:x} (W+1-pop(r)={})",
            w, y, y, u, bl, z, z_exact, u - 1 - q, (u - 1 - q).count_ones(), (1u128 << (w+1)) - r, w + 1 - r.count_ones()
        );
    }
}
